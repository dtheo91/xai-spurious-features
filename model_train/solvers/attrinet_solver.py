import os
import torch
from torch import autograd
import torch.optim as optim
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib.pyplot as plt
from tqdm import tqdm
import wandb
import pandas as pd
import plotly.express as px

from models.attrinet_modules import Discriminator_with_Ada, Generator_with_Ada, CenterLoss, LogisticRegressionModel

from utils.train_utils import to_numpy, save_batch, logscalar

from utils.attribution_utils import ncc, cs, complexity, compactness, flip_ratio
from utils.attribution_utils import create_sparse_mask, create_visual, create_visible_mask, plot_attributions, plot_masks
from utils.attribution_utils import create_tag, create_stripe, create_obstruction, expanded_confounder_pixel

from matplotlib.colors import LinearSegmentedColormap

import copy
from skimage.metrics import structural_similarity as ssim


class task_switch_solver(object):
    """
    Train and test task switching Attri-Net.
    Assign task code to net_g and net_d for task-specific functionality.
    When a task is switched on, net_g generates a mask relevant to that specific task, while the discriminator produces a corresponding value for that mask.
    All hyperparameters are provided by the user in the config file.
    """

    def __init__(self, exp_configs, data_loader):
        """
        Initialize solver
        """

        # Initialize configurations.
        self.exp_configs = exp_configs
        self.use_gpu = exp_configs.use_gpu
        self.mode = exp_configs.mode

        # Set device.
        if self.use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
        #elif self.use_gpu and torch.backends.mps.is_available():
         #   self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        print("Device: {}".format(self.device))

        # Model configurations.
        self.TRAIN_DISEASES = ["Cardiomegaly"]
        self.dataloaders = data_loader
        self.current_training_disease = None

        # Configurations of generator.
        self.img_size = exp_configs.image_size
        self.num_class = len(self.TRAIN_DISEASES)

        # Configurations of latent code generator.
        self.n_fc = exp_configs.n_fc
        self.n_ones = exp_configs.n_ones
        self.num_out_channels = exp_configs.num_out_channels

        # Configurations of classifiers.
        self.logreg_dsratio = exp_configs.lgs_downsample_ratio
        
        self.exp_name = exp_configs.exp_name

        # Miscellaneous.
        self.use_wandb = exp_configs.use_wandb

        if self.mode == "train":
            # Training configurations.
            self.lambda_critic = exp_configs.lambda_critic
            self.lambda_1 = exp_configs.lambda_1
            self.lambda_2 = exp_configs.lambda_2
            self.lambda_3 = exp_configs.lambda_3
            self.lambda_ctr = exp_configs.lambda_centerloss
            self.d_iters = exp_configs.d_iters # more discriminator steps for one generator step
            self.cls_iteration = exp_configs.cls_iteration # more classifier steps for one generator step
            self.num_iters = exp_configs.num_iters # total generator steps
            self.batch_size = exp_configs.batch_size
            self.g_lr = exp_configs.g_lr
            self.d_lr = exp_configs.d_lr
            self.lgs_lr = exp_configs.lgs_lr
            self.weight_decay_lgs = exp_configs.weight_decay_lgs
            self.beta1 = exp_configs.beta1
            self.beta2 = exp_configs.beta2

            # Step size.
            self.sample_step = exp_configs.sample_step
            self.model_valid_step = exp_configs.model_valid_step
            self.lr_update_step = exp_configs.lr_update_step

            # Directories.
            self.ckpt_dir = exp_configs.ckpt_dir
            self.output_dir = exp_configs.output_dir
            self.result_dir = exp_configs.result_dir

            # Data params
            self.dloader_pos = data_loader['train_pos']
            self.dloader_neg = data_loader['train_neg']
            self.valid_loader = data_loader['valid']
            self.vis_loader_pos = data_loader['vis_pos']
            self.vis_loader_neg = data_loader['vis_neg']

            # Create latent code for self.TRAIN_DISEASES tasks
            self.latent_z_task = self.create_task_code()

            # Initialize the models.
            self.init_model(self.device)
            self.net_g.apply(self.weights_init)
            self.net_d.apply(self.weights_init)
            self.optim_g, self.optim_d, self.optim_lgs = self.init_optimizer(self.net_g, self.net_d, self.net_lgs)
            self.lgs_loss = torch.nn.BCEWithLogitsLoss()
            self.center_losses, self.optimizer_centloss = self.init_centerlosses()

            self.net_g_random = None
            #self.layers = None
            self.layer_names = None

        if self.mode == "test":
            self.vis_loader_pos = data_loader['vis_pos']
            self.vis_loader_neg = data_loader['vis_neg']
            self.valid_loader = data_loader['valid']
            self.test_loader = data_loader['test']

            self.model_path = exp_configs.test_model_path
            self.result_dir = self.model_path + "/results"
            self.output_dir = self.model_path + "/output"
            self.image_dir = self.model_path + "/images"

            # Create latent code for self.TRAIN_DISEASES tasks
            self.latent_z_task = self.create_task_code()

            # Load the trained models.
            self.init_model(self.device)
            self.load_model(self.model_path, is_best=True)
            self.threshold = np.loadtxt(os.path.join(self.result_dir, 'best_threshold.txt'))



    def init_centerlosses(self):
        """
        Initialize centerlosses for each task.
        """
        center_losses = {}
        optimizer_centloss = {}
        for disease in self.TRAIN_DISEASES:
            loss = CenterLoss(num_classes=2, feat_dim=self.img_size*self.img_size, device=self.device)
            opt = torch.optim.SGD(loss.parameters(), lr=0.1)
            center_losses[disease] = loss
            optimizer_centloss[disease] = opt
        return center_losses, optimizer_centloss


    def create_task_code(self):
        """
        Create code for each task, e.g. for task 0, the code is [1, 1, ..., 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        """
        latent_z_task = {}
        for i, task in enumerate(self.TRAIN_DISEASES):
            z = torch.zeros([1, self.num_class * self.n_ones], dtype=torch.float)
            start = self.n_ones * i
            end = self.n_ones * (i+1)
            z[:, start:end] = 1
            latent_z_task[task] = z
        return latent_z_task


    def weights_init(self, m):
        """
        Initialize cnn weights.
        """
        classname = m.__class__.__name__
        if classname.find("Conv") != -1:
            m.weight.data = torch.nn.init.kaiming_normal_(m.weight.data, 2)
        elif classname.find("BatchNorm") != -1:
            m.weight.data.normal_(1.0, 0.02)
            m.bias.data.fill_(0)


    def init_model(self, device):
        """
        Initialize generator, disciminator and classifiers.
        """
        print('Initialize networks.')
        self.net_g = Generator_with_Ada(num_classes=self.num_class, img_size=self.img_size, num_masks=1,
                                        act_func="relu", n_fc=8, dim_latent=self.num_class * self.n_ones,
                                        conv_dim=64, in_channels=1, repeat_num=6)
        self.net_d = Discriminator_with_Ada(act_func="relu", conv_dim=64, dim_latent=self.num_class * self.n_ones,
                                       repeat_num=6)

        self.net_g.to(device)
        self.net_d.to(device)

        # Initialize one classifier for each disease.
        self.net_lgs = {}
        for disease in self.TRAIN_DISEASES:
            m = LogisticRegressionModel(
                input_size=self.img_size, num_classes=1, downsample_ratio=self.logreg_dsratio)
            m.to(device)
            self.net_lgs[disease] = m


    def init_optimizer(self, net_g, net_d, net_lgs):
        """
        Initialize optimizers
        """
        optimizer_g = optim.Adam(
            net_g.parameters(),
            lr=self.g_lr,
            betas=(self.beta1, 0.9),
            weight_decay=1e-5,
        )
        optimizer_d = optim.Adam(
            net_d.parameters(),
            lr=self.d_lr,
            betas=(self.beta1, 0.9),
            weight_decay=1e-5,
        )
        optimizer_lgs = {}
        for disease in self.TRAIN_DISEASES:
            opt = torch.optim.Adam(
                    net_lgs[disease].parameters(),
                    lr=self.lgs_lr,
                    weight_decay=self.weight_decay_lgs,
            )
            optimizer_lgs[disease] = opt
        return optimizer_g, optimizer_d, optimizer_lgs

    def calc_gradient_penalty(self, netD, task_code, real_data, fake_data):
        """
        Calculate gradient penalty as in  "Improved Training of Wasserstein GANs"
        https://github.com/caogang/wgan-gp
        """
        LAMBDA = 10
        bs, ch, h, w = real_data.shape
        use_cuda = real_data.is_cuda
        alpha = torch.rand(bs, 1)
        alpha = (
            alpha.expand(bs, int(real_data.nelement() / bs)).contiguous().view(bs, ch, h, w)
        )
        alpha = alpha.to(self.device)
        interpolates = (alpha * real_data + ((1 - alpha) * fake_data)).clone().detach().requires_grad_(True) # CHANGED
        interpolates = interpolates.to(self.device)
        disc_interpolates = netD(interpolates, task_code)

        gradients = autograd.grad(
            outputs=disc_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones(disc_interpolates.size()).to(self.device)
            if use_cuda
            else torch.ones(disc_interpolates.size()),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * LAMBDA
        return gradient_penalty

    def set_require_grads(self, grad_flags):
        """
        Set requires_grad of generator, discriminator, and classifiers to only update one of them.
        """
        # Set requires_grad of net_d to True only during net_d update and to False during net_g or net_lgs update.
        for p in self.net_d.parameters():
            p.requires_grad = grad_flags[0]

        # Set requires_grad of net_g to to True only during net_g update False during net_d or net_lgs update.
        for p in self.net_g.parameters():
            p.requires_grad = grad_flags[1]

        # Set requires_grad of the currently training classifier to True and other classifiers require grad to False during net_lgs update.
        for disease in self.TRAIN_DISEASES:
            model = self.net_lgs[disease]
            if disease == self.current_training_disease:
                for p in model.parameters():
                    p.requires_grad = grad_flags[2]
            else:
                for p in model.parameters():
                    p.requires_grad = False

    def save_checkpoint(self, step, is_best):
        """
        Save the latest model or the best model.
        """
        if is_best:
            suffix = '_best.pth'
            print("save best models at generator iteration: ", step)
        else:
            suffix = '_last.pth'
            print("save last models at generator iteration: ", step)

        torch.save(
            self.net_g.state_dict(),
            f"{self.ckpt_dir}/net_g"+suffix,
        )
        torch.save(
            self.net_d.state_dict(),
            f"{self.ckpt_dir}/net_d"+suffix,
        )
        for disease in self.TRAIN_DISEASES:
            torch.save(
                self.net_lgs[disease].state_dict(),
                f"{self.ckpt_dir}/classifier_of_{disease}"+suffix,
                )
            torch.save(
                self.center_losses[disease].state_dict(),
                f"{self.ckpt_dir}/center_of_{disease}" + suffix,
            )

    def load_model(self, model_path, is_best=True):
        """
        Restore the trained generator, discriminator, classifiers and class centers.
        """
        model_dir = model_path + "/ckpt"
        if is_best:
            print('loading the best model...')
            suffix = '_best.pth'
        else:
            print('loading the best model...')
            suffix = '_last.pth'

        net_g_path = os.path.join(model_dir, 'net_g'+suffix)
        self.net_g.load_state_dict(torch.load(net_g_path, map_location=self.device))

        net_d_path = os.path.join(model_dir, 'net_d'+suffix)
        self.net_d.load_state_dict(torch.load(net_d_path, map_location=self.device))

        for c in range(self.num_class):
            disease = self.TRAIN_DISEASES[c]
            c_file_name = "classifier_of_" + disease +suffix
            c_path = os.path.join(model_dir, c_file_name)
            self.net_lgs[disease].load_state_dict(torch.load(c_path, map_location=self.device))
            # center_file_name = "center_of_" + disease + suffix
            # center_path = os.path.join(model_dir, center_file_name)
            # self.center_losses[disease].load_state_dict(torch.load(center_path))

    def save_vis_samples(self):
        """
        Save the input samples for visualization.
        """
        for disease in self.TRAIN_DISEASES:
            pos_iter = iter(self.vis_loader_pos[disease])
            neg_iter = iter(self.vis_loader_neg[disease])
            pos_data = next(pos_iter)
            pos_imgs, pos_lbls = pos_data['img'], pos_data['label']
            neg_data = next(neg_iter)
            neg_imgs, neg_lbls = neg_data['img'], neg_data['label']
            samples = torch.cat((pos_imgs, neg_imgs))
            lbls = torch.cat((pos_lbls, neg_lbls))
            samples_name = disease + "_input_samples.png"
            path = os.path.join(self.output_dir, samples_name)
            save_batch(to_numpy(samples * 0.5 + 0.5), to_numpy(lbls), None, path) # change values in samples to range [0,1] for visualization


    def save_disease_masks(self, gen_iterations):
        """
        Visualize the disease masks and the dest images during training.
        """
        for disease in self.TRAIN_DISEASES:
            classifier = self.net_lgs[disease]
            pos_iter = iter(self.vis_loader_pos[disease])
            neg_iter = iter(self.vis_loader_neg[disease])
            pos_data = next(pos_iter)
            pos_imgs, pos_lbls = pos_data['img'], pos_data['label']
            neg_data = next(neg_iter)
            neg_imgs, neg_lbls = neg_data['img'], neg_data['label']
            pos_imgs = pos_imgs.to(self.device)
            neg_imgs = neg_imgs.to(self.device)
            task_code = self.latent_z_task[disease]
            task_code = task_code.to(self.device)
            dests_pos, masks_pos = self.net_g(pos_imgs, task_code)
            dests_neg, masks_neg = self.net_g(neg_imgs, task_code)
            masks = torch.cat((masks_pos, masks_neg))
            dests = torch.cat((dests_pos, dests_neg))
            lbls = torch.cat((pos_lbls, neg_lbls))
            y_pred = classifier(masks)
            pred_batch = torch.sigmoid(y_pred)
            dest_name = str(gen_iterations) + "_" + disease + "_dest_samples.png"
            mask_name = str(gen_iterations) + "_" + disease + "_mask_samples.png"
            dest_path = os.path.join(self.output_dir, dest_name)
            mask_path = os.path.join(self.output_dir, mask_name)
            save_batch(to_numpy(dests * 0.5 + 0.5), to_numpy(lbls), to_numpy(pred_batch), dest_path)
            save_batch(to_numpy(-masks), to_numpy(lbls), to_numpy(pred_batch), mask_path)

    def vis_classcenter(self, gen_iterations):
        """
        Visualize the class centers during training.
        """
        for disease in self.TRAIN_DISEASES:
            loss_module = self.center_losses[disease]
            neg_center = loss_module.centers[0].data
            pos_center = loss_module.centers[1].data
            neg_center = to_numpy(neg_center).reshape((self.img_size, self.img_size))
            pos_center = to_numpy(pos_center).reshape((self.img_size, self.img_size))
            filename = str(gen_iterations) + "_" + disease + "_centers.png"
            out_dir = os.path.join(self.ckpt_dir, filename)
            fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(4 * 2, 4 * 1))
            axs[0].imshow(neg_center, cmap="gray")
            title = "neg center of " + disease
            axs[0].set_title(title)
            axs[0].axis('off')
            axs[1].imshow(pos_center, cmap="gray")
            title = "pos center of " + disease
            axs[1].set_title(title)
            axs[1].axis('off')
            plt.savefig(out_dir, bbox_inches='tight')

    def set_mode(self, mode):
        """
        Set the 'train' or 'eval' mode of the networks.
        """
        if mode == "train":
            self.net_g.train()
            self.net_d.train()
            for disease in self.TRAIN_DISEASES:
                self.net_lgs[disease].train()
        if mode == 'eval':
            self.net_g.eval()
            self.net_d.eval()
            for disease in self.TRAIN_DISEASES:
                self.net_lgs[disease].eval()

    def get_batch(self, current_training_disease, which_batch):
        """

        :param current_training_disease:
        :param which_batch:
        :return:
        """
        if which_batch == "pos":
            try:
                batch = next(self.pos_disease_data_iters[current_training_disease])
            except StopIteration:
                self.pos_disease_data_iters[current_training_disease] = iter(
                    self.dloader_pos[current_training_disease])
                batch = next(self.pos_disease_data_iters[current_training_disease])
        elif which_batch == "neg":
            try:
                batch = next(self.neg_disease_data_iters[current_training_disease])
            except StopIteration:
                self.neg_disease_data_iters[current_training_disease] = iter(
                    self.dloader_neg[current_training_disease])
                batch = next(self.neg_disease_data_iters[current_training_disease])

        imgs, lbls = batch['img'], batch['label']
        imgs = imgs.to(self.device)
        lbls = lbls.to(self.device)

        return imgs, lbls

    def train(self):
        """
        Train Model
        """
        # Fetch fixed inputs for visualization.
        self.save_vis_samples()

        # Prepare dataloaders.
        self.neg_disease_data_iters = {}
        self.pos_disease_data_iters = {}
        for disease in self.TRAIN_DISEASES:
            self.neg_disease_data_iters[disease] = iter(self.dloader_neg[disease])
            self.pos_disease_data_iters[disease] = iter(self.dloader_pos[disease])

        # Record classification performance(auc) during training.
        valid_auc = []
        best_auc = 0

        # Use number of iterations to control the training of networks.
        dis_iterations = 0
        classifier_iterations = 0

        # Start training.
        for gen_iterations in range(0, self.num_iters):

            # Train the discriminator d_iters times for one generator iteration.
            if gen_iterations < 25 or gen_iterations % 100 == 0:
                d_iters = 100
                print(" - Doing critic update steps ({} steps)".format(d_iters))
            else:
                d_iters = self.d_iters

            # =================================================================================== #
            #                             1. Train the discriminator                              #
            # =================================================================================== #

            # Only allow the discriminator to be trained.
            self.set_require_grads([True, False, False])

            for _ in range(d_iters):

                # Select a disease to train on and get a positive batch and a negative batch.
                self.current_training_disease = self.TRAIN_DISEASES[dis_iterations % self.num_class]
                imgs_neg, lbls_neg = self.get_batch(self.current_training_disease, which_batch="neg")
                imgs_pos, lbls_pos = self.get_batch(self.current_training_disease, which_batch="pos")

                # Switch the discriminator to a specific disease task and compute critic loss.
                task_code = self.latent_z_task[self.current_training_disease].to(self.device)
                dest, mask = self.net_g(imgs_pos, task_code)
                cri_loss = - self.net_d(imgs_neg, task_code).mean()
                cri_loss += self.net_d(dest, task_code).mean()
                cri_loss += self.calc_gradient_penalty(self.net_d, task_code, imgs_pos, dest.data)

                # Critic update step.
                self.optim_d.zero_grad()
                cri_loss.backward()
                self.optim_d.step()
                dis_iterations += 1
                #print("dis_iterations", dis_iterations)

            # =================================================================================== #
            #                               2. Train the generator                                #
            # =================================================================================== #

            # Only allow the generator to be trained.
            self.set_require_grads([False, True, False])

            # Select a disease to train on and get a positive batch and a negative batch.
            self.current_training_disease = self.TRAIN_DISEASES[gen_iterations % self.num_class]
            imgs_neg, lbls_neg = self.get_batch(self.current_training_disease, which_batch="neg")
            imgs_pos, lbls_pos = self.get_batch(self.current_training_disease, which_batch="pos")

            # Switch the generator to a specific disease task and compute generator loss.
            task_code= self.latent_z_task[self.current_training_disease].to(self.device)
            neg_dests, neg_masks = self.net_g(imgs_neg, task_code)
            pos_dests, pos_masks = self.net_g(imgs_pos, task_code)

            # Discriminator loss.
            gen_loss_d = - self.net_d(pos_dests, task_code).mean() * self.lambda_critic

            # Regularization terms.
            l1_anomaly = torch.mean(torch.abs(torch.mean(pos_masks, dim=1, keepdim=True))) * self.lambda_1
            l1_health = torch.mean(torch.abs(torch.mean(neg_masks, dim=1, keepdim=True))) * self.lambda_2

            # Classifier loss.
            masks_all = torch.cat((neg_masks, pos_masks))
            lbls_all = torch.cat((lbls_neg, lbls_pos))
            disease_idx = self.TRAIN_DISEASES.index(self.current_training_disease)
            classifier = self.net_lgs[self.current_training_disease]
            pred_all = classifier(masks_all)
            classifiers_loss = self.lgs_loss(pred_all.squeeze(), lbls_all[:, disease_idx])
            classifiers_loss = classifiers_loss * self.lambda_3

            # Get center loss.
            center_loss = self.center_losses[self.current_training_disease](masks_all.view(masks_all.size(0), -1),
                                                                            lbls_all[:, disease_idx]) * self.lambda_ctr
            # Total loss.
            gen_loss = gen_loss_d + l1_anomaly + l1_health + classifiers_loss + center_loss

            logdict = {
                "gen_loss": gen_loss,
                "gen_loss_d": gen_loss_d,
                "l1_anomaly": l1_anomaly,
                "l1_health": l1_health,
                "classifiers_loss": classifiers_loss,
                "center_loss": center_loss
            }
            for n, v in logdict.items():
                logscalar(f"per_batch.{n}", v)

            # Update generator.
            self.optim_g.zero_grad()
            if self.lambda_ctr != 0.0:
                self.optimizer_centloss[self.current_training_disease].zero_grad()
            gen_loss.backward()
            self.optim_g.step()
            if self.lambda_ctr != 0.0:
                for param in self.center_losses[self.current_training_disease].parameters():
                    param.grad.data *= (1. / self.lambda_ctr)
                self.optimizer_centloss[self.current_training_disease].step()

            gen_iterations += 1
            #print("gen_iterations", gen_iterations)

            # =================================================================================== #
            #                               3. Train the classifiers                              #
            # =================================================================================== #

            for cls_step in range(self.cls_iteration):
                self.current_training_disease = self.TRAIN_DISEASES[classifier_iterations % self.num_class]
                # Set requires_grad for respective classifier.
                self.set_require_grads([False, False, True])

                imgs_neg, lbls_neg = self.get_batch(self.current_training_disease, which_batch="neg")
                imgs_pos, lbls_pos = self.get_batch(self.current_training_disease, which_batch="pos")

                disease_idx = self.TRAIN_DISEASES.index(self.current_training_disease)
                classifier = self.net_lgs[self.current_training_disease]

                task_code = self.latent_z_task[self.current_training_disease].to(self.device)
                _, neg_masks = self.net_g(imgs_neg, task_code)
                _, pos_masks = self.net_g(imgs_pos, task_code)

                masks_all = torch.cat((neg_masks, pos_masks))
                lbls_all = torch.cat((lbls_neg, lbls_pos))
                pred_all = classifier(masks_all)
                classifiers_loss = self.lgs_loss(pred_all.squeeze(), lbls_all[:, disease_idx])
                classifiers_loss = classifiers_loss * self.lambda_3

                optimizer = self.optim_lgs[self.current_training_disease]
                optimizer.zero_grad()
                classifiers_loss.backward()
                optimizer.step()

                classifier_iterations += 1
                #print("classifier_iterations", classifier_iterations)

            # =================================================================================== #
            #                                 4. Miscellaneous                                    #
            # =================================================================================== #

            # every sample_step, visualze masks of the samples
            if gen_iterations % self.sample_step == 0:
                self.set_mode(mode='eval')
                with torch.no_grad():
                    self.save_disease_masks(gen_iterations)
                self.set_mode(mode='train')

            # every model_valid_step, do validation
            if gen_iterations % self.model_valid_step == 0:
                print(" - model validation-")
                auc, _, _ = self.validation(max_batches=500)
                valid_auc.append(auc)
                print("validation AUC: ", auc)
                print("current best AUC: ", best_auc)
                print("AUC of all epochs: ", valid_auc)

                if best_auc < auc:
                    best_auc = auc
                    logscalar("best_valid_auc", best_auc)
                    logscalar("best_valid_auc step", gen_iterations)
                    self.save_checkpoint(gen_iterations, is_best=True)
                    self.vis_classcenter(gen_iterations)
                    self.get_optimal_thresholds()
                else:
                    self.save_checkpoint(gen_iterations, is_best=False)
                self.set_mode(mode='train')


    def validation(self, max_batches):
        """
        Validation during training.
        """
        self.set_mode(mode='eval')
        valid_pred = []
        valid_true = []
        for c in range(self.num_class):
            valid_pred_c = []
            valid_true_c = []
            valid_pred.append(valid_pred_c)
            valid_true.append(valid_true_c)
        mean_classifier_loss = 0

        with torch.no_grad():
            steps = 0
            classifiers_loss = 0
            diter = iter(self.valid_loader)
            for i in tqdm(range(len(self.valid_loader))):
                data = next(diter)
                valid_data, valid_labels = data["img"], data["label"]
                valid_data = valid_data.to(self.device)
                valid_labels = valid_labels.to(self.device)
                for disease in self.TRAIN_DISEASES:
                    idx = self.TRAIN_DISEASES.index(disease)
                    classifier = self.net_lgs[disease]
                    task_code = self.latent_z_task[disease].to(self.device)
                    _, masks = self.net_g(valid_data, task_code)

                    y_pred_logits = classifier(masks)
                    y_pred = torch.sigmoid(y_pred_logits).squeeze()
                    valid_loss = self.lgs_loss(y_pred_logits.squeeze(), valid_labels[:, idx])

                    valid_pred[idx].append(to_numpy(y_pred))
                    valid_true[idx].append(to_numpy(valid_labels[:, idx]))
                    classifiers_loss += valid_loss * self.lambda_3
                steps += 1
                if max_batches is not None and steps >= max_batches:
                    break
            mean_classifier_loss = mean_classifier_loss/(self.num_class * steps)

        valid_class_auc = np.zeros(self.num_class)
        for c in range(self.num_class):
            valid_true_c = np.concatenate(valid_true[c])
            valid_pred_c = np.concatenate(valid_pred[c])
            valid_auc_mean = roc_auc_score(valid_true_c, valid_pred_c)
            valid_class_auc[c] = valid_auc_mean

        valid_mean_auc = np.mean(valid_class_auc)

        logdict = {
            "valid_cls_loss": mean_classifier_loss,
            "valid_mean_AUC": valid_mean_auc,
        }
        for n, v in logdict.items():
            logscalar(n, v)
        for i, l in enumerate(self.TRAIN_DISEASES):
            logscalar(l + "_AUC", valid_class_auc[i])

        return valid_mean_auc, valid_true, valid_pred


    def test(self, norm_dataloader = None, which_loader="test", save_result=True):
        """
        Test the model. When which_loader is "test", test on the test set. When which_loader is "valid", test on the validation set.
        Test on validation set in order to get the best threshold for each disease.
        When which_loader is "testBB", test on the samples that have bounding box.
        testBB set with bounding box is small and some trained diseases do not have positive samples in this set, therefore treatly differently when compute auc.

        """

        if which_loader == "test":
            if norm_dataloader is None:
                data_loader = self.test_loader
            else:
                data_loader = norm_dataloader
        if which_loader == "valid":
            data_loader = self.valid_loader
        if which_loader == "testBB":
            data_loader = self.dataloaders["BB_test"]

        self.set_mode(mode='eval')
        test_pred = []
        test_true = []

        for c in range(self.num_class):
            test_pred_c = []
            test_true_c = []
            test_pred.append(test_pred_c)
            test_true.append(test_true_c)

        with torch.no_grad():
            diter = iter(data_loader)
            for i in tqdm(range(len(data_loader))):
                data = next(diter)
                test_data, test_labels = data["img"], data["label"]
                test_data = test_data.to(self.device)
                test_labels = test_labels.to(self.device)

                for disease in self.TRAIN_DISEASES:
                    classifier = self.net_lgs[disease]
                    task_code = self.latent_z_task[disease].to(self.device)
                    _, masks = self.net_g(test_data, task_code)

                    y_pred_logits = classifier(masks)
                    y_pred = torch.sigmoid(y_pred_logits).squeeze()

                    idx = self.TRAIN_DISEASES.index(disease)
                    test_pred[idx].append(to_numpy(y_pred))
                    test_true[idx].append(to_numpy(test_labels[:, idx]))

            if which_loader == "testBB":
                pred = []
                true = []
                for c in range(self.num_class):
                    if len(test_true_c) > 0:
                        test_true_c = np.concatenate(test_true[c], axis=0)
                    else:
                        test_true_c = []
                    if len(test_pred_c) > 0:
                        test_pred_c = np.concatenate(test_pred[c], axis=0)
                    else:
                        test_pred_c = []
                    pred.append(test_pred_c)
                    true.append(test_true_c)

            else:
                test_class_auc = np.zeros(self.num_class)
                pred = []
                true = []
                for c in range(self.num_class):
                    test_true_c = np.concatenate(test_true[c])
                    test_pred_c = np.concatenate(test_pred[c])
                    pred.append(test_pred_c)
                    true.append(test_true_c)
                    test_auc_mean = roc_auc_score(test_true_c, test_pred_c)
                    test_class_auc[c] = test_auc_mean

                test_auc_mean = np.mean(test_class_auc)
                print("test_mean_AUC: " + str(test_auc_mean))
                for c in range(self.num_class):
                    print(self.TRAIN_DISEASES[c] + " auc: ", test_class_auc[c])

        pred = np.asarray(pred).T
        true = np.asarray(true).T

        if save_result:
            if which_loader == "valid":
                auc_path = os.path.join(self.result_dir,'val_auc.txt')
                pred_path = os.path.join(self.result_dir, 'val_pred.txt')
                true_path = os.path.join(self.result_dir, 'val_true.txt')
            elif which_loader == "test":
                if norm_dataloader is None:
                    auc_path = os.path.join(self.result_dir,'test_auc.txt')
                    pred_path = os.path.join(self.result_dir, 'test_pred.txt')
                    true_path = os.path.join(self.result_dir, 'test_true.txt')
                else:
                    auc_path = os.path.join(self.result_dir,'test_norm_auc.txt')
                    pred_path = os.path.join(self.result_dir, 'test_norm_pred.txt')
                    true_path = os.path.join(self.result_dir, 'test_norm_true.txt')

            np.savetxt(auc_path, np.array([test_auc_mean]))
            np.savetxt(pred_path, pred)
            np.savetxt(true_path, true)

        if which_loader == "testBB":
            return pred, true
        else:
            return pred, true, test_auc_mean


    def get_optimal_thresholds(self, save_result=True):
        """
        Get the optimal thresholds for each disease on the validation set.
        Select the threshold that maximizes the sum of sensitivity and specificity (Youden index).
        """
        pred, true, valid_auc = self.test(which_loader="valid")
        print("validation auc: ", valid_auc)
        best_threshold = {}
        threshold = []
        for i in range(len(self.TRAIN_DISEASES)):
            disease = self.TRAIN_DISEASES[i]
            statics = {}
            p = pred[:, i]
            t = true[:, i]
            statics['fpr'], statics['tpr'], statics['threshold'] = roc_curve(t, p, pos_label=1)
            sensitivity = statics['tpr']
            specificity = 1 - statics['fpr']
            # Compute Youden index.
            sum = sensitivity + specificity
            best_t = statics['threshold'][np.argmax(sum)]
            best_threshold[disease] = best_t
            threshold.append(best_t)
        threshold = np.asarray(threshold)
        
        if save_result:
            path = os.path.join(self.result_dir,'best_threshold.txt')
            np.savetxt(path, threshold)

    def create_random_model(self):
        """
        Create a random model by copying the original model and randomizing its weights.

        Note:
        - This method is assumed to be a method of a class (hence 'self' parameter).
        - The original model and the 'which_model' attribute should be defined in the class before calling this method.

        Returns:
        - None
        """
        self.net_g_random = copy.deepcopy(self.net_g)
        self.layer_names = ["conv1", "up", "bn_layers2", "bn_layers1", "down", "layer0"]

    def get_attributes(self, input, label_idx):
        """
        Get the attribute map of the given input image with respect to a specific disease.
        """
        disease = self.TRAIN_DISEASES[label_idx]
        task_code = self.latent_z_task[disease].to(self.device)
        input = input.to(self.device)
        attrs = self.net_g(input, task_code)[1]
        return attrs
    
    def get_attributes_random(self, input, label_idx):
        """
        Get the attribute map of the given input image with respect to a specific disease.
        """
        disease = self.TRAIN_DISEASES[label_idx]
        task_code = self.latent_z_task[disease].to(self.device)
        input = input.to(self.device)
        attrs = self.net_g_random(input, task_code)[1]
        return attrs

    def get_probs(self, inputs, label_idx):
        """
        Get the probability of the given input image with respect to a specific disease.
        """
        disease = self.TRAIN_DISEASES[label_idx]
        classifier = self.net_lgs[disease]
        attrs = self.get_attributes(inputs, label_idx)
        pred_logits = classifier(attrs)
        prob = torch.sigmoid(pred_logits)
        return prob, classifier

    def reshape_weights(self, weights_1d):
        len = max(weights_1d.shape)
        len_sqrt = int(np.sqrt(len))
        weights_2d = weights_1d.reshape((len_sqrt, len_sqrt))
        return weights_2d

    def upsample_weights(self, weights_2d, target_size):
        #print(weights_2d.shape)
        source_size = weights_2d.shape[0]
        up_ratio = int(target_size/source_size)
        upsampled_weights = np.kron(weights_2d, np.ones((up_ratio, up_ratio)))
        return upsampled_weights

    def get_weightedmap(self, mask, lgs): # lgs is the logistic regression classifier
        #print(lgs.linear.weight.data)
        weights = to_numpy(lgs.linear.weight.data)
        weights = self.reshape_weights(weights)
        weights = self.upsample_weights(weights, target_size=320)
        weightedmap = np.multiply(to_numpy(mask.squeeze()), weights)
        return weightedmap
    
    def attribution_samples(self, norm_dataloader):
        """
        Perform attribution analysis on a set of samples.

        Parameters:
            norm_dataloader (DataLoader): DataLoader for zero contaminated samples.

        Returns:
            None
        """
        self.set_mode(mode='eval')

        # Setup Dataloaders
        data_loader_cont = iter(self.test_loader)
        data_loader_norm = iter(norm_dataloader)

        flipped_samples = 0
        all_samples = 0
        positive_samples = 0
        negative_samples = 0

        with torch.no_grad():
            while True:
                try:
                    ######### Sampling Policy #########
                    spu_data = next(data_loader_cont)
                    norm_data = next(data_loader_norm)

                    if spu_data is None:
                        print("Spu Data is None")
                        break

                    all_samples += 1
                    if int(spu_data['label'].item()) == 1:
                        positive_samples += 1
                    else:
                        negative_samples += 1

                    while int(spu_data['label'].item()) != 0 & int(spu_data['contaim_label'].item()) != 1:
                        spu_data = next(data_loader_cont)
                        norm_data = next(data_loader_norm)
                        
                        all_samples += 1
                        if int(spu_data['label'].item()) == 1:
                            positive_samples += 1
                        else:
                            negative_samples += 1

                    spu_img = spu_data['img'].to(self.device)
                    norm_img = norm_data['img'].to(self.device)

                    spu_y_pred_output, _ = self.get_probs(spu_img, 0)
                    norm_y_pred_output, _ = self.get_probs(norm_img, 0)

                    if spu_y_pred_output.item() > self.threshold.item():
                        spu_y_pred = 1
                    else:
                        spu_y_pred = 0

                    if norm_y_pred_output.item() > self.threshold.item():
                        norm_y_pred = 1
                    else:
                        norm_y_pred = 0

                    #spu_y_pred = torch.sigmoid(self.model(spu_img)).round()
                    #norm_y_pred = torch.sigmoid(self.model(norm_img)).round()

                    if spu_y_pred == 1 and norm_y_pred==0:
                        flipped_samples += 1
                    #####################################
                except StopIteration:
                    break

        print("Number of Flipped Samples in Test: ", flipped_samples)
        print("Number of Positive Samples in Test: ", positive_samples)
        print("Number of Negative Samples in Test: ", negative_samples)
        print("Number of All Samples in Test: ", all_samples)

        path = os.path.join(self.result_dir, 'num_flipped_samples_test.txt')
        np.savetxt(path, np.array([flipped_samples]))

        path = os.path.join(self.result_dir, 'num_positive_samples_test.txt')
        np.savetxt(path, np.array([positive_samples]))

        path = os.path.join(self.result_dir, 'num_negative_samples_test.txt')
        np.savetxt(path, np.array([negative_samples]))

        path = os.path.join(self.result_dir, 'num_all_samples_test.txt')
        np.savetxt(path, np.array([all_samples]))
                
    def evaluate_attribution(self, num_samples, norm_dataloader, name, type, font_path, visual_threshold, randomize=False):
        """
        Evaluate attribution methods on a set of samples.

        Parameters:
            num_samples (int): Number of samples to evaluate.
            norm_dataloader (DataLoader): DataLoader for zero contaminated samples.
            name (str): Name of the evaluation method.
            type (str): Type of the Contamination.
            font_path (str): Path to the font file.

        Returns:
            None
        """
        # Setup Model 
        self.set_mode(mode='eval')

        if type == "tag":
            confounder = create_tag(font_path)   
            ratio =  0.00427734375 #0.01953125 #0.00427734375 # Equivalent to taking 438 pixels from 320x320 pixels  
            num_pixels = 438
        if type == "stripe":
            confounder = create_stripe()
            ratio = 0.03125 # Equivalent to taking 3200 pixels from 320x320 pixels
            num_pixels = 3200
        if type == "dark":
            confounder = create_obstruction()
            ratio = 0.0765625 # Equivalent to taking 7840 pixels from 320x320 pixels
            num_pixels = 7840

        expanded_confounder = expanded_confounder_pixel(confounder)

        # Setup Metrics
        sensitivity_values = [[] for _ in range(1)] # Model
        target_sensitivity_values = [[] for _ in range(1)] # Model
        target_sensitivity_values_visual = [[] for _ in range(1)] # Model
        target_sensitivity_values_ssim_raw = [[] for _ in range(1)] # Model
        target_sensitivity_values_ssim = [[] for _ in range(1)] # Model
        flip_ratio_values = [[] for _ in range(1)] # Model
        complexity_values = [[] for _ in range(1)] # User
        compactness_values = [[] for _ in range(1)] # User
        sensitivity_values_user = [[] for _ in range(1)] # User

        if randomize: 
            self.create_random_model()
            ncc_random_values = [[] for _ in range(len(self.layer_names))] # Model
            ncc_random_values_ssim = [[] for _ in range(len(self.layer_names)) ] # Model

        # Setup Dataloaders
        data_loader_cont = iter(self.test_loader)
        data_loader_norm = iter(norm_dataloader)

        figsize = (10, 10)
        colormap_spider = {'Attri-Net': 'dodgerblue'}

        # Setup Figure
        # 1. Feature Attribution Figure
        fig, axes = plt.subplots(nrows=2, ncols=6, figsize=figsize)
        # 2. Mask Figure
        fig_mask, axes2 = plt.subplots(nrows=2, ncols=6, figsize=figsize)
        # 3. Single Images Figure
        fig_single, axes3 = plt.subplots()
        # 4. Single Images Figure
        fig_single2, axes4 = plt.subplots()

        iterations = 0
        with torch.no_grad():
            while iterations < num_samples:
                print(iterations)
                ######### Sampling Policy #########
                spu_data = next(data_loader_cont)
                norm_data = next(data_loader_norm)

                while int(spu_data['label'].item()) != 0 & int(spu_data['contaim_label'].item()) != 1:
                    spu_data = next(data_loader_cont)
                    norm_data = next(data_loader_norm)

                spu_img = spu_data['img'].to(self.device)
                norm_img = norm_data['img'].to(self.device)

                spu_y_pred_output, lgs = self.get_probs(spu_img, 0)
                norm_y_pred_output, lgs = self.get_probs(norm_img, 0)

                #target_label_spu = 0
                #target_label_norm = 0
                #target_label_spu_random = 0

                if spu_y_pred_output.item() >= self.threshold.item():
                    spu_y_pred = 1
                else:
                    spu_y_pred = 0

                if norm_y_pred_output.item() >= self.threshold.item():
                    norm_y_pred = 1
                else:
                    norm_y_pred = 0

                #print(f"spu_y_pred: {spu_y_pred}")
                #print(f"norm_y_pred: {norm_y_pred}")
                #print(f"threshold: {self.threshold.item()}")

                if spu_y_pred == 1 and norm_y_pred==0:
                    #####################################
                    spu_attr = to_numpy(self.get_attributes(spu_img, 0)).squeeze(0)
                    norm_attr = to_numpy(self.get_attributes(norm_img, 0)).squeeze(0)
                    #spu_attr = np.expand_dims(self.get_weightedmap(spu_attr, lgs), axis=0)
                    #norm_attr = np.expand_dims(self.get_weightedmap(norm_attr, lgs), axis=0)
                    if randomize:
                        random_attr = []
                        self.create_random_model()
                        self.net_g_random.eval()
                        for a in range(6):
                            if a == 0:
                                self.net_g_random.conv1.weight.uniform_(-1,1)
                            if a == 1:
                                self.net_g_random.up1.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.up1.transconv1.weight.uniform_(-1,1)
                                self.net_g_random.up2.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.up2.transconv1.weight.uniform_(-1,1)
                            if a == 3: 
                                self.net_g_random.bn_layer0.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer0.style2.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer0.conv1.weight.uniform_(-1,1)
                                self.net_g_random.bn_layer0.conv2.weight.uniform_(-1,1)

                                self.net_g_random.bn_layer1.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer1.style2.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer1.conv1.weight.uniform_(-1,1)
                                self.net_g_random.bn_layer1.conv2.weight.uniform_(-1,1)

                                self.net_g_random.bn_layer2.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer2.style2.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer2.conv1.weight.uniform_(-1,1)
                                self.net_g_random.bn_layer2.conv2.weight.uniform_(-1,1)
                            if a == 2:
                                self.net_g_random.bn_layer3.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer3.style2.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer3.conv1.weight.uniform_(-1,1)
                                self.net_g_random.bn_layer3.conv2.weight.uniform_(-1,1)

                                self.net_g_random.bn_layer4.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer4.style2.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer4.conv1.weight.uniform_(-1,1)
                                self.net_g_random.bn_layer4.conv2.weight.uniform_(-1,1)

                                self.net_g_random.bn_layer5.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer5.style2.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.bn_layer5.conv1.weight.uniform_(-1,1)
                                self.net_g_random.bn_layer5.conv2.weight.uniform_(-1,1)
                            if a == 4:
                                self.net_g_random.down1.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.down1.conv1.weight.uniform_(-1,1)
                                self.net_g_random.down2.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.down2.conv1.weight.uniform_(-1,1)
                            if a == 5:
                                self.net_g_random.layer0.style1.transform.linear.bias.uniform_(-1,1)
                                self.net_g_random.layer0.conv1.weight.uniform_(-1,1)
                            #if a == 5:
                            #    for p in [1,3,5,7,9,11,13,15]:
                             #       self.net_g_random.fcs.mapping[p].linear.bias.detach().uniform_(-1,1)
                            random_attr.append(to_numpy(self.get_attributes_random(spu_img, 0)).squeeze(0))
                    #########################################

                    spu_attr_sign = np.abs(spu_attr)
                    norm_attr_sign = np.abs(norm_attr)
                    if randomize:
                        for a in range(len(random_attr)):
                            random_attr[a] = np.abs(random_attr[a])

                    ######## Create Visual and Masks ########
                    spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                    norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                    if randomize:
                        for a in range(len(random_attr)):
                            random_attr[a] = create_visual(random_attr[a].squeeze(0), clip=None, smooth=None)
                    sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels)

                    visible_mask = create_visible_mask(spu_attr_visible, threshold=visual_threshold)
                    #print(sparse_mask[sparse_mask != 0].flatten().shape)
                    #########################################

                    ######## Plot Images #########
                    if iterations < 3: 
                        axes3.imshow(spu_img.cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                        axes3.imshow(spu_attr_visible, 
                                vmin=-1, vmax=1, 
                                cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                                alpha=0.8
                                )
                        axes3.set_xticks([])
                        axes3.set_yticks([])
                        fig_single.savefig(os.path.join(self.output_dir, f'Attri-Net_{type}_{iterations}.png'), bbox_inches='tight')

                        axes4.imshow(norm_img.cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                        axes4.imshow(norm_attr_visible, 
                                vmin=-1, vmax=1, 
                                cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                                alpha=0.8
                                )
                        axes4.set_xticks([])
                        axes4.set_yticks([])
                        fig_single2.savefig(os.path.join(self.output_dir, f'Attri-Net_{type}_{iterations}_norm.png'), bbox_inches='tight')

                        if randomize:
                            fig_single_random, axes5 = plt.subplots()
                            for a in range(len(random_attr)):
                                axes5.imshow(spu_img.cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                                axes5.imshow(random_attr[a], 
                                        vmin=-1, vmax=1, 
                                        cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                                        alpha=0.8
                                        )
                                axes5.set_xticks([])
                                axes5.set_yticks([])
                                fig_single_random.savefig(os.path.join(self.output_dir, f'Attri-Net_{type}_{iterations}_random_{self.layer_names[a]}.png'), bbox_inches='tight')

                        plot_attributions(axes, 0, iterations, spu_img, spu_attr_visible, 
                                            norm_img, norm_attr_visible, "Attri-Net")
                        plot_masks(axes2, 0, iterations, spu_img, sparse_mask, visible_mask, "Attri-Net")
                    #########################################

                    ####### Calculate Metrics ########        
                    # Confounder Sensitivity
                    sensitivity_values[0].append(cs(sparse_mask, confounder))
                    # Confounder Sensitivity User 
                    sensitivity_values_user[0].append(cs(visible_mask, confounder))
                    # Target Sensitivity
                    target_sensitivity_values[0].append(ncc(spu_attr, norm_attr))
                    target_sensitivity_values_visual[0].append(ncc(spu_attr_visible, norm_attr_visible))
                    target_sensitivity_values_ssim_raw[0].append(ssim(spu_attr.squeeze(0), norm_attr.squeeze(0), data_range=2))
                    target_sensitivity_values_ssim[0].append(ssim(spu_attr_visible, norm_attr_visible, data_range=1))

                    # Flip Ratio
                    mask = torch.from_numpy(sparse_mask).to(self.device) 
                    #plt.imshow(sparse_mask, cmap="gray")
                    #plt.title("Sparse Mask")
                    #plt.show()
                    flipped_mask = 1 - mask
                    #plt.imshow(flipped_mask, cmap="gray")
                    #plt.title("Flipped Mask")
                    #plt.show()
                    image = (spu_img.squeeze(0).squeeze(0) * flipped_mask).float()
                    image2 = (norm_img.squeeze(0).squeeze(0) * mask).float()
                    #plt.imshow(image, cmap="gray")
                    #plt.title("Image")
                    #plt.show()
                    #plt.imshow(image2, cmap="gray")
                    #plt.title("Image2")
                    #plt.show()
                    image = image + image2
                    #plt.imshow(image, cmap="gray")
                    #plt.title("Removal")
                    #plt.show()
                    output, _ = self.get_probs(image.unsqueeze(0).unsqueeze(0), 0)
                    if output.item() > self.threshold.item():
                        prediction = 1
                    else:
                        prediction = 0
                    flip_ratio_values[0].append(prediction)

                    # Model randomization
                    #ncc_random_values[0].append(ncc(spu_attr_random_sign, spu_attr_sign))
                    if randomize: 
                        for a in range(len(random_attr)):
                            ncc_random = ncc(spu_attr_visible, random_attr[a])
                            ncc_random_values[a].append(ncc_random)
                            #print(f"NCC: Name: {explainer.name}, Layer {self.layer_names[a]}: {ncc_random}")

                            ssim_random = ssim(spu_attr_visible, random_attr[a], data_range=1)
                            ncc_random_values_ssim[a].append(ssim_random)
                            #print(f"SSIM: Name: {explainer.name}, Layer {self.layer_names[a]}: {ssim_random}")
                    # Complexity
                    complexity_values[0].append(complexity(spu_attr_visible))
                    # Compactness
                    compactness_values[0].append(compactness(visible_mask, expanded_confounder))
                    #########################################

                    iterations += 1

            ####### Take Mean of all Metrics ########
            mean_sensitivity = np.mean(np.asarray(sensitivity_values), axis=1) 
            mean_ncc = 1-(np.mean( ((np.asarray(target_sensitivity_values)+1) / 2), axis=1))
            mean_ncc_original = np.mean(np.asarray(target_sensitivity_values), axis=1)


            mean_ncc_visual = 1 - np.mean(np.asarray(target_sensitivity_values_visual), axis=1)
            mean_ncc_original_visual = np.mean(np.asarray(target_sensitivity_values_visual), axis=1)

            mean_ssim = np.mean(np.asarray(target_sensitivity_values_ssim), axis=1)
            mean_ssim_raw = np.mean(np.asarray(target_sensitivity_values_ssim_raw), axis=1)
            
            mean_flip_ratio = np.mean((np.asarray(flip_ratio_values)-1)*-1, axis=1)
            #mean_ncc_random = 1-np.mean(np.asarray(ncc_random_values), axis=1)
            #mean_ncc_random_original = np.mean(np.asarray(ncc_random_values), axis=1)
            mean_complexity = np.mean(np.asarray(complexity_values), axis=1)
            mean_compactness = np.mean(np.asarray(compactness_values), axis=1)
            mean_sensitivity_user = np.mean(np.asarray(sensitivity_values_user), axis=1)

            if randomize:
                mean_ncc_random = 1-np.mean(np.abs(np.asarray(ncc_random_values)), axis=1)
                mean_ncc_random_original = np.mean(np.abs(np.asarray(ncc_random_values)), axis=1)
                mean_random_ssim = np.mean(np.asarray(ncc_random_values_ssim), axis=1)
            #########################################

            ###########  LOGGING  ###########
            fig.tight_layout()
            fig.savefig(os.path.join(self.output_dir, f'attribution_maps_{name}.png'))

            fig_mask.tight_layout()
            fig_mask.savefig(os.path.join(self.output_dir, f'masks_{name}.png'))

            names = ["Attri-Net"]   
            path = os.path.join(self.result_dir, name+'_names.txt')
            np.savetxt(path, names, fmt="%s")
            path = os.path.join(self.result_dir, name+'_faithful_model.txt')
            np.savetxt(path, mean_flip_ratio)
            path = os.path.join(self.result_dir, name+'_complete_model.txt')
            np.savetxt(path, mean_sensitivity)

            path = os.path.join(self.result_dir, name+'_contrastive_model.txt')
            np.savetxt(path, mean_ncc)
            path = os.path.join(self.result_dir, name+'_contrative_model_original.txt')
            np.savetxt(path, mean_ncc_original)

            path = os.path.join(self.result_dir, name+'_contrastive_model_visual.txt')
            np.savetxt(path, mean_ncc_visual)
            path = os.path.join(self.result_dir, name+'_contrative_model_original_visual.txt')
            np.savetxt(path, mean_ncc_original_visual)

            path = os.path.join(self.result_dir, name+'_contrastive_model_ssim_raw.txt')
            np.savetxt(path, mean_ssim_raw)
            path = os.path.join(self.result_dir, name+'_contrastive_model_ssim.txt')
            np.savetxt(path, mean_ssim)

            #path = os.path.join(self.result_dir, name+'_dependent_model.txt')
            #np.savetxt(path, mean_ncc_random)
            #path = os.path.join(self.result_dir, name+'_dependent_model_original.txt')
            #np.savetxt(path, mean_ncc_random_original)

            path = os.path.join(self.result_dir, name+'_complete_user.txt')
            np.savetxt(path, mean_sensitivity_user)
            path = os.path.join(self.result_dir, name+'_complex_user.txt')
            np.savetxt(path, mean_complexity)
            path = os.path.join(self.result_dir, name+'_compact_user.txt')
            np.savetxt(path, mean_compactness)

            if randomize:
                path = os.path.join(self.result_dir, name+'_dependent_model.txt')
                np.savetxt(path, mean_ncc_random)
                path = os.path.join(self.result_dir, name+'_dependent_model_original.txt')
                np.savetxt(path, mean_ncc_random_original)
                path = os.path.join(self.result_dir, name+'_dependent_model_ssim.txt')
                np.savetxt(path, mean_random_ssim)


            ####### Spider Plot ########
            r = []
            for i in range(1):
                r.append(mean_flip_ratio[i].item())
                r.append(mean_ncc[i].item())
                r.append(mean_compactness[i].item())
                r.append(mean_complexity[i].item())
                r.append(mean_sensitivity_user[i].item())
                if randomize:
                    r.append(np.mean(mean_ncc_random).item())
                else:
                    r.append(0)

            CATEGORIES = []
            CATEGORIES_SINGLE = ['Faithful', 'Contrastive', "Compact", "Simple", "Complete", 'Model Dependent']
            for _ in range(1):
                CATEGORIES = CATEGORIES + CATEGORIES_SINGLE

            METHODS = []
            for _ in range(len(CATEGORIES_SINGLE)):
                METHODS.append("Attri-Net")

            df = pd.DataFrame(dict(
                    value = r,
                    variable = CATEGORIES, 
                    Method = METHODS))
           
            fig_spider = px.line_polar(df, r = 'value', theta = 'variable', line_close = True,
                                color = 'Method', color_discrete_map =colormap_spider, 
                                range_r=[0, 1])
            
            fig_spider.update_layout(polar=dict(radialaxis_angle=-45))
            
            fig_spider.write_image(os.path.join(self.output_dir, f'spiderplot_{name}.png'))
            #########################################

            if self.use_wandb:
                wandb.log({name+"_attributions": fig})
                wandb.log({name+"_masks": fig_mask})
                wandb.log({name+"_spiderplot": fig_spider})
            #########################################

    def create_images_positives(self, num_samples, norm_dataloader):
        """
        Create Positive Images for non contaminated model
        """
        # Setup Model 
        self.set_mode(mode='eval')

        # Setup Dataloaders
        data_loader_norm = iter(norm_dataloader)

        fig_single, axes1 = plt.subplots()

        directory = self.image_dir
        if not os.path.exists(directory):
            os.makedirs(directory)

        iterations = 0
        with torch.no_grad():
            while iterations < num_samples:
                print(iterations)
                ######### Sampling Policy #########
                norm_data = next(data_loader_norm)

                while int(norm_data['label'].item()) != 1:
                    norm_data = next(data_loader_norm)

                norm_img = norm_data['img'].to(self.device)

                norm_y_pred_output, lgs = self.get_probs(norm_img, 0)

                if norm_y_pred_output.item() >= self.threshold.item():
                    norm_y_pred = 1
                else:
                    norm_y_pred = 0


                if norm_y_pred==1:
                    #####################################
                    norm_attr = to_numpy(self.get_attributes(norm_img, 0)).squeeze(0)

                    norm_attr_sign = np.abs(norm_attr)

                    ######## Create Visual and Masks ########
                    norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)

                    ######## Plot Images #########
                    np.save(os.path.join(directory,f'Attri-Net_{iterations}_attribution_pos.npy'), norm_attr_visible)
                    np.save(os.path.join(directory,f'Attri-Net_{iterations}_image_pos.npy'), norm_img.detach().cpu().numpy())

                    axes1.imshow(norm_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                    axes1.imshow(norm_attr_visible, 
                            vmin=-1, vmax=1,
                            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                            alpha=0.8
                            )
                    axes1.set_xticks([])
                    axes1.set_yticks([])
                    fig_single.savefig(os.path.join(directory, f'Attri-Net_{iterations}_pos.png'), bbox_inches='tight')
                    #########################################

                    iterations+=1

    def create_images(self, num_samples, norm_dataloader, type):
        """
        Create Sample Images
        """
        # Setup Model 
        self.set_mode(mode='eval')

        directory = self.image_dir
        if not os.path.exists(directory):
            os.makedirs(directory)

        # Setup Dataloaders
        data_loader_cont = iter(self.test_loader)
        data_loader_norm = iter(norm_dataloader)

        fig_single, axes1 = plt.subplots() # overlaped img and attr positive
        fig_single2, axes2 = plt.subplots() # overlaped img and attr negative

        iterations = 0
        with torch.no_grad():
            while iterations < num_samples:
                print(iterations)
                ######### Sampling Policy #########
                spu_data = next(data_loader_cont)
                norm_data = next(data_loader_norm)

                while int(spu_data['label'].item()) != 0 & int(spu_data['contaim_label'].item()) != 1:
                    spu_data = next(data_loader_cont)
                    norm_data = next(data_loader_norm)

                spu_img = spu_data['img'].to(self.device)
                norm_img = norm_data['img'].to(self.device)

                spu_y_pred_output, lgs = self.get_probs(spu_img, 0)
                norm_y_pred_output, lgs = self.get_probs(norm_img, 0)

                if spu_y_pred_output.item() >= self.threshold.item():
                    spu_y_pred = 1
                else:
                    spu_y_pred = 0

                if norm_y_pred_output.item() >= self.threshold.item():
                    norm_y_pred = 1
                else:
                    norm_y_pred = 0

                if spu_y_pred == 1 and norm_y_pred==0:
                    #####################################
                    spu_attr = to_numpy(self.get_attributes(spu_img, 0)).squeeze(0)
                    norm_attr = to_numpy(self.get_attributes(norm_img, 0)).squeeze(0)

                    spu_attr_sign = np.abs(spu_attr)
                    norm_attr_sign = np.abs(norm_attr)

                    ######## Create Visual and Masks ########
                    spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                    norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)


                    ######## Plot Images #########
                    np.save(os.path.join(directory,f'Attri-Net_{type}_{iterations}_attribution_pos.npy'), spu_attr_visible)
                    np.save(os.path.join(directory,f'Attri-Net_{type}_{iterations}_attribution_neg.npy'), norm_attr_visible)

                    np.save(os.path.join(directory,f'Attri-Net_{type}_{iterations}_image_pos.npy'), spu_img.detach().cpu().numpy())
                    np.save(os.path.join(directory,f'Attri-Net_{type}_{iterations}_image_neg.npy'), norm_img.detach().cpu().numpy())

                    axes1.imshow(spu_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                    axes1.imshow(spu_attr_visible, 
                            vmin=-1, vmax=1,
                            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                            alpha=0.8
                            )
                    axes1.set_xticks([])
                    axes1.set_yticks([])
                    fig_single.savefig(os.path.join(directory, f'Attri-Net_{type}_{iterations}_pos.png'), bbox_inches='tight')

                    axes2.imshow(norm_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                    axes2.imshow(norm_attr_visible, 
                            vmin=-1, vmax=1, 
                            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                            alpha=0.8
                            )
                    axes2.set_xticks([])
                    axes2.set_yticks([])
                    fig_single2.savefig(os.path.join(directory, f'Attri-Net_{type}_{iterations}_neg.png'), bbox_inches='tight')
                    #########################################

                    iterations+=1



